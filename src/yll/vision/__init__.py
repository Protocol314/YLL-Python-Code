"""영상 검출 어댑터. ultralytics/torch는 import하지 않는다(호출자가 배열로 넘긴다)."""

from .convert import frame_from_arrays, model_id_from_weights

__all__ = ["frame_from_arrays", "model_id_from_weights"]
