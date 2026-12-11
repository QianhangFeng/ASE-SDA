"""Our Q-Former "semantic encoder" for ASE-SDA.

In the original ASE-SDA paper, the semantic encoder is a BART encoder that only does
self-attention, plus a learned query matrix that gets glued onto the audio features.
Our idea is to swap that out for a Q-Former (from BLIP-2): a small set of learned
query vectors that *cross-attend* to the audio tokens, so each query can go and pick
out whatever part of the clip it finds useful. The queries basically replace the
paper's learned matrix.

We build it the same way LOAE does in build_audio_qformer (LOAE/models/base_captioning.py),
using the BLIP-2 BERT code in models/Qformer.py.
"""

import torch
from torch import nn

from models.Qformer import BertConfig, BertLMHeadModel


class QFormerEncoder(nn.Module):
    def __init__(self, num_query_tokens=32, num_layers=2, audio_width=768,
                 hidden_size=768, cross_attention_freq=1):
        super().__init__()
        # Start from the default BERT-base config and change what we need.
        # num_query_tokens: how many query vectors we learn (32 is what BLIP-2 uses).
        # num_layers: we keep it small (2) because Clotho is a small dataset.
        # audio_width: size of the audio tokens coming out of the encoder (768 after the adapter).
        # cross_attention_freq=1 means every layer has a cross-attention block to the audio.
        config = BertConfig()
        config.hidden_size = hidden_size
        config.num_hidden_layers = num_layers
        config.encoder_width = audio_width
        config.add_cross_attention = True
        config.cross_attention_freq = cross_attention_freq
        config.query_length = num_query_tokens
        # BERT uses 12 attention heads, so the hidden size has to split evenly between them
        # (this mostly matters for the tiny models in our unit tests).
        if hidden_size % config.num_attention_heads:
            raise ValueError("Q-Former hidden_size must be divisible by its 12 attention heads.")

        qformer = BertLMHeadModel(config)
        # BLIP-2 also uses the Q-Former for text, but we only ever send queries through it,
        # so we throw away the text parts: the language-model head, the word/position
        # embeddings and the text feed-forward layers. The queries have their own
        # feed-forward (intermediate_query / output_query) so nothing we use is lost.
        qformer.cls = None
        qformer.bert.embeddings.word_embeddings = None
        qformer.bert.embeddings.position_embeddings = None
        for layer in qformer.bert.encoder.layer:
            layer.intermediate = None
            layer.output = None
        self.bert = qformer.bert

        # The learned queries themselves: shape [1, N, hidden], copied for every clip in the batch.
        # Initialised with small random values, same as BLIP-2 / LOAE.
        self.query_tokens = nn.Parameter(torch.zeros(1, num_query_tokens, hidden_size))
        self.query_tokens.data.normal_(mean=0.0, std=config.initializer_range)
        self.num_query_tokens = num_query_tokens

    def forward(self, audio_tokens, attention_mask):
        """audio_tokens [B, T, audio_width], attention_mask [B, T] bool -> [B, N, hidden].

        Clips have different lengths in our pipeline, so audio_tokens is padded and
        attention_mask says which positions are real. Passing it as encoder_attention_mask
        makes sure the queries never attend to the padding.
        """
        if audio_tokens.ndim != 3 or attention_mask.shape != audio_tokens.shape[:2]:
            raise ValueError("Audio tokens and attention mask have incompatible shapes.")
        # Same queries for every clip in the batch.
        queries = self.query_tokens.expand(audio_tokens.shape[0], -1, -1)
        outputs = self.bert(
            query_embeds=queries,                    # what does the attending
            encoder_hidden_states=audio_tokens,      # what gets attended to (keys/values)
            encoder_attention_mask=attention_mask.long(),
            return_dict=True,
        )
        # One output vector per query: this is our compressed "summary" of the clip.
        return outputs.last_hidden_state
