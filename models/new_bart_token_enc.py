import csv
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
import torch.nn as nn
from pathlib import Path

import pytorch_lightning as pl

from transformers import BartForConditionalGeneration, BartConfig, BartTokenizer
from transformers.modeling_outputs import BaseModelOutput

from tools.optim_utils import get_optimizer
from warmup_scheduler import GradualWarmupScheduler

from models.audio_encoder_config import AudioEncoderConfig
from models.audio_encoder import AudioEncoderModel
from data_handling.aac_tokenizer import AACTokenizer
from .token_encoder import TokenEncoder, Projection
from .qformer_encoder import QFormerEncoder
from .augment import mask_aware_mixup, resize_spec

from tools.utils import decode_output
token_path = Path(__file__).resolve().parents[1] / "settings" / "tokenizer.json"

class BartCaptionModel(pl.LightningModule):

    def __init__(self, config):
        super(BartCaptionModel, self).__init__()

        self.config = config
        # encoder
        encoder_config = AudioEncoderConfig(
            **config["audio_encoder_args"],
            audio_args=config["audio_args"],
            hidden_size=config["token_encoder_args"]["hidden_size"],
        )
        self.encoder = AudioEncoderModel(encoder_config)
        

        self.freeze_token_encoder = False
        
        self.freeze_decoder = False
        
        
        dropout_rate = 0.5

        self.decoder_pretrained = config["text_decoder_args"].get("pretrained", False)
        # The two augmentations from the paper (see models/augment.py for how they work).
        # Mixup: blends each clip with another clip from the batch. In the original code it
        # only touched the input of the semantic encoder and the raw audio stayed clean,
        # so we do the same here (now the "semantic encoder" is the Q-Former).
        self.use_mixup = config.get("data_args", {}).get("mixup", False)
        # Spectrogram noise: the training collator adds "specs" to the batch when
        # data_args.use_spec is true. spec_layout decides how the spectrogram is lined up
        # with the tokens before adding it.
        self.spec_layout = config.get("data_args", {}).get("spec_layout", "freq_as_tokens")

        token_args = config['token_encoder_args']
        hidden_size = token_args['hidden_size']
        decoder_width = config['text_decoder_args']['hidden_size']
        # Which "semantic encoder" to use:
        #   "qformer" = our version, learned queries that cross-attend to the audio (BLIP-2 style)
        #   "bart"    = the paper-style encoder (self-attention only), kept so we can still compare
        # If the key is missing we fall back to "bart" so older configs/tests still work.
        self.token_encoder_type = token_args.get('type', 'bart')
        if self.token_encoder_type == 'qformer':
            self.qformer = QFormerEncoder(
                num_query_tokens=token_args.get('num_query_tokens', 32),
                num_layers=token_args.get('qformer_layers', 2),
                audio_width=hidden_size,
                hidden_size=hidden_size,
            )
            # In the paper the decoder gets both the audio features (h) and the semantic
            # features (s). We copy that by putting the query outputs and the audio tokens
            # one after the other: [queries ; audio tokens]. Setting this to false gives a
            # pure BLIP-2 style bottleneck where the decoder only sees the queries.
            self.use_audio_tokens = token_args.get('use_audio_tokens', True)
            # The queries and audio tokens are stacked along the sequence (not the features
            # like the old code), so the projection only needs 768 -> 768 instead of 1536 -> 768.
            self.token_proj = Projection(hidden_size, decoder_width, dropout_rate=dropout_rate)
        elif self.token_encoder_type == 'bart':
            self.token_proj = Projection(2*hidden_size, decoder_width, dropout_rate=dropout_rate)
            self.token_encoder = TokenEncoder(config)
        else:
            raise ValueError(f"Unknown token_encoder_args.type {self.token_encoder_type!r}; use 'bart' or 'qformer'.")

        # bart decoder
        decoder_name = config["text_decoder_args"]["name"]

        if self.decoder_pretrained:
            print("Use PreTrained BART")
            self.tokenizer = BartTokenizer.from_pretrained(decoder_name)
            self.vocab_size = len(self.tokenizer)
            self.decoder = BartForConditionalGeneration.from_pretrained(decoder_name)
        else:
            print("Use Transformer")
            tokenizer_file = config["text_decoder_args"].get("tokenizer_path") or token_path
            self.tokenizer = AACTokenizer.from_file(tokenizer_file)
            self.vocab_size = self.tokenizer.get_vocab_size()
            self.decoder = BartForConditionalGeneration(self.config_Small(decoder_name)) # Samll, Base
        
        self.decoder.model.encoder = None

        if self.freeze_token_encoder and self.token_encoder_type == 'bart':
            freeze(self.token_encoder)
            
        if self.freeze_decoder:
            freeze(self.decoder)
            # freeze(self.token_proj)

        self.loss_fct = nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=0.2)
        
        self.validation_step_outputs = []

    def forward_encoder(self, audio_batch):
        return self.encoder(audio_batch)

    def forward_token_encoder(self, encoder_outputs, attention_mask):
        if self.freeze_token_encoder:
            self.token_encoder.eval()
        return self.token_encoder(encoder_outputs, attention_mask)

    def forward_decoder(self, text, encoder_outputs, encoder_mask):
        if self.decoder_pretrained:
            text_tokens = self.tokenizer(text,
                        padding='longest',
                        truncation=True,
                        max_length=30,
                        return_tensors="pt")   
            input_ids = text_tokens["input_ids"].to(self.device)
            attention_mask = text_tokens["attention_mask"].to(self.device)
        else:
            input_ids = []
            attention_mask = []
            res = self.tokenizer.encode_batch(text)
            for text_token in res:
                input_ids.append(text_token.ids)
                attention_mask.append(text_token.attention_mask)

            input_ids=torch.tensor(input_ids).to(self.device)
            attention_mask=torch.tensor(attention_mask).to(self.device)

        decoder_targets = input_ids.masked_fill(
            input_ids == self.tokenizer.pad_token_id, -100
        )

        decoder_input_ids = shift_tokens_right(
            decoder_targets, self.decoder.config.pad_token_id, self.decoder.config.decoder_start_token_id
        )

        if self.freeze_decoder:
            self.decoder.eval()
        decoder_outputs = self.decoder(
            decoder_attention_mask=attention_mask,
            decoder_input_ids=decoder_input_ids,
            encoder_outputs=BaseModelOutput(last_hidden_state=encoder_outputs),
            attention_mask=encoder_mask.long(),
            return_dict=True,
        )
        
        lm_logits = decoder_outputs["logits"]

        loss = self.loss_fct(lm_logits.view(-1, self.vocab_size), decoder_targets.view(-1))
            
        return loss

    def encode_audio(self, audio_batch, training=False):
        audio_embs, attention_mask = self.forward_encoder(audio_batch)
        if self.token_encoder_type == 'qformer':
            return self.encode_audio_qformer(audio_batch, audio_embs, attention_mask, training)
        # Baseline (paper-style) path. We keep a copy of each clip's real mask because mixup
        # makes the mask wider, and the spectrogram should still match the clip's own length.
        audio_mask = attention_mask
        token_input, token_mask = audio_embs, attention_mask
        if training and self.use_mixup:
            token_input, token_mask, _ = mask_aware_mixup(audio_embs, attention_mask)
            attention_mask = token_mask  # spots that only the partner clip had are now "real" too
        token_embs = self.forward_token_encoder(token_input, token_mask)
        combined = torch.cat((token_embs, audio_embs), dim=-1)
        if training:
            spec_noise = self.spec_noise(audio_batch, audio_mask, audio_embs.shape[-1])
            if spec_noise is not None:
                # The original code added the spectrogram to both halves of [semantic ; audio],
                # so we do the same here.
                combined = combined + torch.cat((spec_noise, spec_noise), dim=-1)
        context = self.token_proj(combined)  # [batch, max_tokens, decoder_width]
        return context.masked_fill(~attention_mask.unsqueeze(-1), 0), attention_mask

    def encode_audio_qformer(self, audio_batch, audio_embs, attention_mask, training):
        """Our Q-Former path: audio tokens -> queries -> [queries ; audio] -> projection.

        Returns the "memory" the decoder cross-attends to, plus its mask.
        """
        # Step 1: mixup (training only). Only the Q-Former sees the mixed audio, the raw
        # audio tokens we pass to the decoder further down stay clean, like in the paper.
        qformer_input, qformer_mask = audio_embs, attention_mask
        if training and self.use_mixup:
            qformer_input, qformer_mask, _ = mask_aware_mixup(audio_embs, attention_mask)
        # Step 2: the queries look at the audio and give us N summary vectors per clip.
        query_embs = self.qformer(qformer_input, qformer_mask)  # [batch, num_queries, hidden]
        # Every query is always "real" (no padding), so its mask is all ones.
        query_mask = attention_mask.new_ones(query_embs.shape[:2])
        # Step 3: build what the decoder will look at.
        if self.use_audio_tokens:
            audio_part = audio_embs
            # Spectrogram noise goes on the audio tokens only (the paper's placement, right
            # before the projection), so the queries never see it.
            if training:
                spec_noise = self.spec_noise(audio_batch, attention_mask, audio_embs.shape[-1])
                if spec_noise is not None:
                    audio_part = audio_embs + spec_noise
            memory = torch.cat((query_embs, audio_part), dim=1)  # [batch, num_queries + max_tokens, hidden]
            memory_mask = torch.cat((query_mask, attention_mask), dim=1)
        else:
            memory, memory_mask = query_embs, query_mask
        # Step 4: project into the decoder's size and zero out padding positions.
        context = self.token_proj(memory)  # [batch, memory_len, decoder_width]
        return context.masked_fill(~memory_mask.unsqueeze(-1), 0), memory_mask

    def spec_noise(self, audio_batch, attention_mask, width):
        """Turn the batch's mel spectrograms into noise with the same shape as the audio tokens.

        Returns None when the batch has no specs, i.e. validation batches or runs with
        use_spec turned off, so callers can just skip the addition.
        """
        specs = audio_batch.get("specs")
        if specs is None:
            return None
        noise = resize_spec(
            specs.to(attention_mask.device, torch.float32), audio_batch["spec_lengths"],
            attention_mask.sum(1).tolist(), width, self.spec_layout,
        )
        return noise.masked_fill(~attention_mask.unsqueeze(-1), 0)

    def forward(self, audio_batch, captions):
        context, attention_mask = self.encode_audio(audio_batch, training=True)
        return self.forward_decoder(captions, context, attention_mask)

    def training_step(self, batch, batch_idx, dataloader_idx=None):
        audio_batch, captions, names = batch
        if audio_batch is None or captions is None:
            return
        loss = self.forward(audio_batch, captions)
        return loss

   
    def validation_step(self, batch, batch_idx):
        audio_batch, gt_captions, names = batch
        if audio_batch is None:
            return
        pred_captions = []
        encoder_context = self.encode_audio(audio_batch)
        
        for beamsize in range(2, 5):
            output = self.generate(encoder_context=encoder_context, num_beams=beamsize)
            pred_captions.append(output)

        res = {'pred_captions': pred_captions, 'gt_captions': gt_captions, 'names': names}
        self.validation_step_outputs.append(res)

    def on_validation_epoch_end(self):
        outputs = self.validation_step_outputs
        if not outputs:
            raise RuntimeError(
                "No valid validation audio was loaded; check the dataset paths and files."
            )

        from eval_metrics import evaluate_metrics

        pred_captions_2 = []
        pred_captions_3 = []
        pred_captions_4 = []
        gt_captions = []
        names = []

        for output in outputs:
            pred_captions_2.extend(output['pred_captions'][0])
            pred_captions_3.extend(output['pred_captions'][1])
            pred_captions_4.extend(output['pred_captions'][2])
            gt_captions.extend(output['gt_captions'])
            names.extend(output['names'])
        
        captions_pred_2, captions_gt = decode_output(pred_captions_2, gt_captions, names)
        captions_pred_3, captions_gt = decode_output(pred_captions_3, gt_captions, names)
        captions_pred_4, captions_gt = decode_output(pred_captions_4, gt_captions, names)

        captions_preds = [captions_pred_2, captions_pred_3, captions_pred_4]

        metrics = [evaluate_metrics(captions_pred, captions_gt) for captions_pred in captions_preds]
        spiders = [metric['spider']['score'] for metric in metrics]
        spider = max(spiders)

        self.log("spider", value=spider, sync_dist=True)
        self.save_captions(captions_preds, captions_gt, spiders)

        self.validation_step_outputs.clear()

    def save_captions(self, captions_preds, captions_gt, spiders):
        """Save the captions from each validation epoch to a CSV so we can actually read them.

        Before this, the captions only existed long enough to compute SPIDEr. Now each epoch
        writes captions_epochXX.csv into the run's logging folder, with one column per beam
        size (its SPIDEr is in the column name) and the 5 human captions next to them.
        """
        log_dir = getattr(self.logger, "log_dir", None) if self._trainer is not None else None
        if not log_dir or not self.trainer.is_global_zero:
            return
        os.makedirs(log_dir, exist_ok=True)
        path = os.path.join(log_dir, f"captions_epoch{self.current_epoch:02d}.csv")
        ref_keys = sorted(k for k in captions_gt[0] if k.startswith("caption_"))
        with open(path, "w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                ["file_name"] + [f"beam{b}_spider_{s:.4f}" for b, s in zip((2, 3, 4), spiders)] + ref_keys
            )
            for row, refs in enumerate(captions_gt):
                writer.writerow(
                    [refs["file_name"]]
                    + [preds[row]["caption_predicted"] for preds in captions_preds]
                    + [refs[k] for k in ref_keys]
                )

    def parameter_groups(self):
        """Give the Q-Former its own learning rate.

        The Q-Former and its queries start from random weights, and the config lr (4e-6)
        is way too small for that, so they get optim_args.qformer_lr (1e-4 by default).
        Everything else keeps optim_args.lr. The print is there so we can check in the
        log that the split actually happened.
        """
        base_lr = self.config['optim_args']['lr']
        trainable = [(n, p) for n, p in self.named_parameters() if p.requires_grad]
        if self.token_encoder_type != 'qformer':
            return [{"params": [p for _, p in trainable], "lr": base_lr}]
        qformer_lr = self.config['optim_args'].get('qformer_lr', base_lr)
        qformer = [p for n, p in trainable if n.startswith('qformer.')]
        rest = [p for n, p in trainable if not n.startswith('qformer.')]
        print(f"Optimizer groups: qformer {sum(p.numel() for p in qformer):,} params at lr {qformer_lr}; "
              f"rest {sum(p.numel() for p in rest):,} params at lr {base_lr}")
        return [{"params": qformer, "lr": qformer_lr}, {"params": rest, "lr": base_lr}]

    def configure_optimizers(self):
        optimizer = get_optimizer(self.parameter_groups(),
                            lr=self.config['optim_args']['lr'],
                            betas=self.config['optim_args']['betas'],
                            eps=self.config['optim_args']['eps'],
                            momentum=self.config['optim_args']['momentum'],
                            weight_decay=self.config['optim_args']['weight_decay'],
                            optimizer_name=self.config['optim_args']['optimizer_name'])

        scheduler_temp = torch.optim.lr_scheduler.StepLR(optimizer, 10, 0.1)
        scheduler_warmup = GradualWarmupScheduler(optimizer, multiplier=1, total_epoch=5, after_scheduler=scheduler_temp)
        
        return {"optimizer": optimizer, "lr_scheduler": scheduler_warmup}

    def generate(self,
                 audio_batch=None,
                 encoder_context=None,
                 use_nucleus_sampling=False,
                 num_beams=3,
                 max_length=30,
                 min_length=2,
                 top_p=0.9,
                 repetition_penalty=1.0,
                 ):
        if encoder_context is None:
            if audio_batch is None:
                raise ValueError("audio_batch or encoder_context is required.")
            encoder_context = self.encode_audio(audio_batch)
        context, attention_mask = encoder_context
        decoder_input_ids = torch.full(
            (context.shape[0], 1), self.decoder.config.decoder_start_token_id,
            dtype=torch.long, device=context.device,
        )
        generation_options = {
            "do_sample": use_nucleus_sampling,
            "num_beams": 1 if use_nucleus_sampling else num_beams,
        }
        if use_nucleus_sampling:
            generation_options["top_p"] = top_p
        outputs = self.decoder.generate(
            encoder_outputs=BaseModelOutput(last_hidden_state=context),
            attention_mask=attention_mask.long(),
            decoder_input_ids=decoder_input_ids,
            max_length=max_length,
            min_length=min_length,
            repetition_penalty=repetition_penalty,
            **generation_options,
        )
        if self.decoder_pretrained:  
            captions = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
        else:
            outputs=outputs.cpu().numpy().tolist()      
            captions = self.tokenizer.decode_batch(outputs)

        return captions
     
    def config_Small(self, decoder_name):
        bart_config = BartConfig.from_pretrained(decoder_name)

        bart_config.max_position_embeddings=self.config['text_decoder_args']['hidden_size']
        bart_config.decoder_ffn_dim=2048
        bart_config.encoder_ffn_dim=2048
        bart_config.decoder_attention_heads=8 # 8
        bart_config.encoder_attention_heads=8 # 8
        bart_config.d_model=self.config['text_decoder_args']['hidden_size'] # 768
        
        bart_config.decoder_layers=6
        bart_config.encoder_layers=6

        bart_config.dropout=0.2
        bart_config.num_beams=4 # 3
        bart_config.vocab_size=self.vocab_size
        bart_config.bos_token_id = self.tokenizer.bos_token_id
        bart_config.pad_token_id = self.tokenizer.pad_token_id
        bart_config.eos_token_id = self.tokenizer.eos_token_id

        return bart_config
      
def shift_tokens_right(input_ids: torch.Tensor, pad_token_id: int, decoder_start_token_id: int):
    """
    Shift input ids one token to the right.
    """
    shifted_input_ids = input_ids.new_zeros(input_ids.shape)
    shifted_input_ids[:, 1:] = input_ids[:, :-1].clone()
    shifted_input_ids[:, 0] = decoder_start_token_id

    if pad_token_id is None:
        raise ValueError("self.model.config.pad_token_id has to be defined.")
    # replace possible -100 values in labels by `pad_token_id`
    shifted_input_ids.masked_fill_(shifted_input_ids == -100, pad_token_id)

    return shifted_input_ids

def freeze(item):
    for name, param in item.named_parameters():
        param.requires_grad = False
