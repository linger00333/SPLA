"""Single-backbone YOLOv5 with the existing train/test call interface."""
from models.yolo import Model


class SingleModalModel(Model):
    def forward(self, x, x2=None, augment=False, profile=False):
        result = super().forward(x, augment=augment, profile=profile)
        return result if self.training else (result[0], None, result[1])
