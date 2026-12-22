"""Check identical regions, one JPEG roundtrip per arm, and lossless caches."""
import io
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image, JpegImagePlugin

import make_order_control as control


reference = next((Path(control.TRAIN)/'0_real').glob('*'))
with Image.open(reference) as image:
    tables = image.quantization
    sampling = JpegImagePlugin.get_sampling(image)
sampling = sampling if sampling in (0, 1, 2) else 2
rng = np.random.default_rng(7)
for width, height in ((256, 256), (512, 512), (375, 500), (128, 128), (1024, 768)):
    original = Image.fromarray(rng.integers(0, 256, (height, width, 3), dtype=np.uint8))
    region, geometry = control.fixed_region(original)
    edge = min(512, max(256, min(width, height)))
    assert region.size == (edge, edge)
    if min(width, height) >= 256:
        left, top, right, bottom = geometry['crop_box']
        assert np.array_equal(np.asarray(region), np.asarray(original)[top:bottom, left:right])
    a, b = control.process_pair(region, tables, sampling)
    assert a.size == b.size == (256, 256)
    if edge == 256:
        assert np.array_equal(np.asarray(a), np.asarray(b))
    for result in (a, b):
        cache = io.BytesIO()
        result.save(cache, 'PNG', compress_level=3)
        cache.seek(0)
        with Image.open(cache) as decoded:
            assert np.array_equal(np.asarray(result), np.asarray(decoded))
    print((width, height), 'region', region.size, 'OK')

with tempfile.TemporaryDirectory(prefix='order_control_smoke_', dir='/mnt/data/reviewcode_data') as directory:
    root = Path(directory)
    source = root/'source.png'
    Image.fromarray(rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)).save(source)
    relative = 'test/example/1_fake/sample.png'
    for arm in control.ARMS:
        (root/arm/relative).parent.mkdir(parents=True)
    record = control.build_pair((str(source), str(reference), relative, str(root)))
    assert 'error' not in record, record
    assert record['geometry']['crop_box'] == (0, 0, 512, 512)
    assert all((root/arm/relative).exists() for arm in control.ARMS)
    assert record['mean_absolute_pixel_difference'] > 0
    print('Paired file-writing path OK')
