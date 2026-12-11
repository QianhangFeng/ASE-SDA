"""Q-Former token encoder: learned queries cross-attend to the masked audio tokens.

Replaces the paper's learned query matrix + self-attention BART encoder. Built the same
way as LOAE's ``build_audio_qformer`` (BLIP-2 BERT layers with cross-attention), with the
text-only parts removed because only the query path is used.
"""

import torch
from torch import nn

from models.Qformer import BertConfig, BertLMHeadModel


class QFormerEncoder(nn.Module):
    def __init__(self, num_query_tokens=32, num_layers=2, audio_width=768,
                 hidden_size=768, cross_attention_freq=1):
        super().__init__()
        config = BertConfig()
        config.hidden_size = hidden_size
        config.num_hidden_layers = num_layers
        config.encoder_width = audio_width
        config.add_cross_attention = True
        config.cross_attention_freq = cross_attention_freq
        config.query_length = num_query_tokens
        if hidden_size % config.num_attention_heads:
            raise ValueError("Q-Former hidden_size must be divisible by its 12 attention heads.")

        qformer = BertLMHeadModel(config)
        # Only the query path is used: drop the LM head, text embeddings and text feed-forward.
        qformer.cls = None
        qformer.bert.embeddings.word_embeddings = None
        qformer.bert.embeddings.position_embeddings = None
        for layer in qformer.bert.encoder.layer:
            layer.intermediate = None
            layer.output = None
        self.bert = qformer.bert

        self.query_tokens = nn.Parameter(torch.zeros(1, num_query_tokens, hidden_size))
        self.query_tokens.data.normal_(mean=0.0, std=config.initializer_range)
        self.num_query_tokens = num_query_tokens

    def forward(self, audio_tokens, attention_mask):
        """audio_tokens [B, T, audio_width], attention_mask [B, T] bool -> [B, N, hidden]."""
        if audio_tokens.ndim != 3 or attention_mask.shape != audio_tokens.shape[:2]:
            raise ValueError("Audio tokens and attention mask have incompatible shapes.")
        queries = self.query_tokens.expand(audio_tokens.shape[0], -1, -1)
        outputs = self.bert(
            query_embeds=queries,
            encoder_hidden_states=audio_tokens,
            encoder_attention_mask=attention_mask.long(),
            return_dict=True,
        )
        return outputs.last_hidden_state
