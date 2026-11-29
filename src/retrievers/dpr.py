import torch
from src.retrievers.models.encoder import TransformerEncoder

class DPR:
    def __init__(self, cfg):
        self.cfg = cfg
        self.__load_models()
    
    def __load_models(self):
        self.query_encoder = TransformerEncoder(self.cfg)
        self.document_encoder = TransformerEncoder(self.cfg)

        for encoder, key in [(self.query_encoder, "query_encoder_weights_path"),
                             (self.document_encoder, "document_encoder_weights_path")]:
            path = self.cfg.model.get(key, None)
            if path:
                encoder.load_state_dict(torch.load(path, map_location="cpu"))

    

        

