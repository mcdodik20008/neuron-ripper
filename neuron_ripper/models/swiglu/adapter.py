"""Access to a decoder with separate gate, up and down projections."""

from neuron_ripper.models.registry import validate_supported_model

from .surgery import mask_ffn


class GatedMLPAdapter:
    """Expose the decoder, gated FFNs, and their output projections to experiments."""

    def __init__(self, model):
        validate_supported_model(model)
        self.model = model
        self.decoder = model.model
        self.ffns = tuple(layer.mlp for layer in self.decoder.layers)
        self.down_projections = tuple(ffn.down_proj for ffn in self.ffns)

    def mask_channels(self, removals):
        return mask_ffn(self.model, removals)


SwiGLUAdapter = GatedMLPAdapter
