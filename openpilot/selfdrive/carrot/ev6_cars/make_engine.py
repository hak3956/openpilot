"""How the network of hud_cars.py was made, on an Orin NX whose driving model is not at work (a minute and a half, 2 GB):
    /opt/carrot-jetlink/venv/bin/python3 make_engine.py yolox_tiny.onnx .
The file is that of the YOLOX release 0.1.1rc0 (Megvii, Apache-2.0, sha256 427cc366d34e27ff...), with onnx 1.23.0. The weights are the same,
kept in half precision. It takes the camera's Y, U and V instead of B, G and R, a picture of 672 x 384, and tells only of what is on a road:
a person, a bicycle, a car, a motorcycle, a bus and a truck. It is cut into two halves that take equally long, where only three tensors go
from one to the other. An engine is for one version of TensorRT and one kind of chip."""
from pathlib import Path
import sys

import numpy as np
import onnx
import tensorrt as trt
from onnx import TensorProto, helper, numpy_helper

WIDE, HIGH = 672, 384
BETWEEN = ['577', '621', '662']  # what the first half tells the second
theirs, folder = sys.argv[1], Path(sys.argv[2])
model = onnx.load(theirs)
graph = model.graph
picture, told = graph.input[0].name, graph.output[0].name
color = np.array([[1.164, 2.018, 0.], [1.164, -.391, -.813], [1.164, 0., 1.596]], np.float32)  # BT.601, to B, G and R of 0..255
graph.initializer.extend([
  numpy_helper.from_array(color.reshape(3, 3, 1, 1), 'color'),
  numpy_helper.from_array(-color @ np.array([16, 128, 128], np.float32), 'color_zero'),
  numpy_helper.from_array(np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12], np.int64), 'kinds'),  # place, size, whether at all, COCO's kinds
])
graph.node.insert(0, helper.make_node('Conv', ['yuv', 'color', 'color_zero'], [picture], 'color', kernel_shape=[1, 1]))
graph.node.append(helper.make_node('Gather', [told, 'kinds'], ['found'], 'found', axis=2))
del graph.input[:], graph.output[:], graph.value_info[:]
places = sum(WIDE // step * (HIGH // step) for step in (8, 16, 32))
graph.input.append(helper.make_tensor_value_info('yuv', TensorProto.FLOAT, [1, 3, HIGH, WIDE]))
graph.output.append(helper.make_tensor_value_info('found', TensorProto.FLOAT, [1, places, 11]))

halves, kept = [], []
for one in graph.initializer:
  value = numpy_helper.to_array(one)
  if value.dtype == np.float32 and value.size > 64:
    kept.append(numpy_helper.from_array(value.astype(np.float16), one.name + '_half'))
    halves.append(helper.make_node('Cast', [one.name + '_half'], [one.name], one.name + '_cast', to=TensorProto.FLOAT))
  else:
    kept.append(one)
del graph.initializer[:]
graph.initializer.extend(kept)
nodes = halves + list(graph.node)
del graph.node[:]
graph.node.extend(nodes)
model.producer_name = 'YOLOX-tiny (Megvii, Apache-2.0), changed for HL Pilot: tools/jetlink/cars/make_engine.py'
onnx.checker.check_model(model)
model = onnx.shape_inference.infer_shapes(model)

log = trt.Logger(trt.Logger.WARNING)
for half, ends in enumerate(((['yuv'], BETWEEN), (BETWEEN, ['found'])), 1):
  builder = trt.Builder(log)
  net = builder.create_network()
  if not trt.OnnxParser(net, log).parse(onnx.utils.Extractor(model).extract_model(*ends).SerializeToString()):
    sys.exit('The model cannot be read')
  config = builder.create_builder_config()
  config.set_flag(trt.BuilderFlag.FP16)
  config.builder_optimization_level = 1  # of 5: as fast as the one that takes twice as long to build
  raw = builder.build_serialized_network(net, config)
  if raw is None:
    sys.exit('The model cannot be built')
  (folder / f'yolox_tiny.{half}.trt{trt.__version__}.engine').write_bytes(bytes(raw))
