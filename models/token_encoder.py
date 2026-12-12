"""BART audio token encoder with an explicit padding mask."""

from torch import nn
from transformers import BartConfig
from transformers.models.bart.modeling_bart import BartEncoder

from models.bart_resources import bart_source


class Projection(nn.Module):
    def __init__(self, input_size, output_size, dropout_rate=0.5):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(input_size, output_size),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
        )

    def forward(self, features):
        return self.layers(features)


class TokenEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden_size = config["token_encoder_args"]["hidden_size"]
        source, options = bart_source(config["text_decoder_args"], config_only=True)
        bart_config = BartConfig.from_pretrained(source, **options)
        bart_config.d_model = hidden_size
        bart_config.max_position_embeddings = config["token_encoder_args"].get(
            "max_position_embeddings", 8192
        )
        self.input_projection = Projection(hidden_size, hidden_size)
        self.token_encoder = BartEncoder(bart_config)
        self.token_encoder.embed_tokens = None

    def forward(self, audio_features, attention_mask):
        if audio_features.ndim != 3 or attention_mask.shape != audio_features.shape[:2]:
            raise ValueError("Audio features and attention mask have incompatible shapes.")
        if audio_features.shape[1] > self.token_encoder.config.max_position_embeddings:
            raise ValueError("Increase token_encoder_args.max_position_embeddings for this audio length.")
        inputs = self.input_projection(audio_features)
        inputs = inputs.masked_fill(~attention_mask.unsqueeze(-1), 0)
        outputs = self.token_encoder(  # [batch, max_tokens, hidden_size]
            inputs_embeds=inputs,
            attention_mask=attention_mask.long(),
            return_dict=True,
        )
        return outputs.last_hidden_state.masked_fill(~attention_mask.unsqueeze(-1), 0)
