"""Native image preprocessing and token accounting without model artifacts."""

import base64
import io
import unittest
from importlib.util import find_spec

from tools.atem import ValidationError
from tools.vision import FRAME, PATCH, expand_patches, image_grid, image_payload


@unittest.skipUnless(find_spec("PIL"), "requires server image dependencies")
class VisionTests(unittest.TestCase):
    def test_mixed_images(self):
        from PIL import Image

        parts = []
        for color, fmt in (("green", "JPEG"), ("red", "PNG")):
            buf = io.BytesIO()
            Image.new("RGB", (64, 24), color).save(buf, fmt)
            data = base64.b64encode(buf.getvalue()).decode()
            parts.append(
                {
                    "type": "input_image",
                    "image_url": f"data:image/{fmt.lower()};base64,{data}",
                }
            )
        messages = [{"role": "user", "content": parts}]
        rgb = image_payload(messages, True)
        self.assertEqual(len(rgb), 2 * (4 + 3 * 3 * 28 * 28))
        self.assertEqual(FRAME.unpack_from(rgb), (3, 1))
        self.assertGreater(rgb[5], rgb[4])
        self.assertEqual(rgb[-3:], bytes([255, 0, 0]))
        span = [200080] + [PATCH] * 3 + [200081]
        self.assertEqual(expand_patches([PATCH, 7, PATCH], rgb), span + [7] + span)
        with self.assertRaises(ValidationError):
            expand_patches([PATCH], rgb)
        with self.assertRaises(ValidationError):
            image_payload(messages, False)

    def test_vision_validation_guards(self):
        from PIL import Image
        from tools.vision import decode_image

        # Malformed / truncated PNG (corrupt zlib stream -> ValidationError)
        buf = io.BytesIO()
        Image.new("RGB", (16, 16), "blue").save(buf, "PNG")
        truncated = base64.b64encode(buf.getvalue()[:-32]).decode()
        with self.assertRaises(ValidationError):
            decode_image(f"data:image/png;base64,{truncated}")

        # >8 MiB base64 payload cap
        oversized = "A" * (8 * 1024 * 1024 + 4)
        with self.assertRaises(ValidationError):
            decode_image(f"data:image/png;base64,{oversized}")

        # >12 megapixel cap (4000 x 3001 = 12,004,000 pixels)
        big_buf = io.BytesIO()
        Image.new("1", (4000, 3001), 0).save(big_buf, "PNG")
        big_b64 = base64.b64encode(big_buf.getvalue()).decode()
        with self.assertRaises(ValidationError):
            decode_image(f"data:image/png;base64,{big_b64}")

        # Animated PNG (is_animated=True -> ValidationError)
        anim_buf = io.BytesIO()
        f1 = Image.new("RGB", (16, 16), "red")
        f2 = Image.new("RGB", (16, 16), "green")
        f1.save(anim_buf, "PNG", save_all=True, append_images=[f2])
        anim_b64 = base64.b64encode(anim_buf.getvalue()).decode()
        with self.assertRaises(ValidationError):
            decode_image(f"data:image/png;base64,{anim_b64}")

        # >4 images per request
        valid_b64 = base64.b64encode(buf.getvalue()).decode()
        five = [
            {"type": "input_image", "image_url": f"data:image/png;base64,{valid_b64}"}
            for _ in range(5)
        ]
        with self.assertRaises(ValidationError):
            image_payload([{"role": "user", "content": five}], True)


class GridTests(unittest.TestCase):
    def test_budget(self):
        self.assertEqual(image_grid(3000, 2100), (38, 26))
        self.assertEqual(image_grid(697, 325), (24, 11))
        self.assertEqual(image_grid(3000, 2100, 256), (19, 13))
        self.assertEqual(image_grid(448, 448), (16, 16))
        self.assertEqual(image_grid(8, 8), (1, 1))
        for limit in (1, 256, 512, 1024, 2048, 4096):
            for w, h in (
                (1, 12000000),
                (12000000, 1),
                (500, 200),
                (500, 500),
                (91, 139),
            ):
                cols, rows = image_grid(w, h, limit)
                self.assertTrue(1 <= cols * rows <= limit)
        for invalid in (0, 4097):
            with self.assertRaises(ValidationError):
                image_grid(448, 448, invalid)

    def test_mixed_spans(self):
        rgb = (
            FRAME.pack(1, 2)
            + bytes(2 * 28 * 28 * 3)
            + FRAME.pack(3, 1)
            + bytes(3 * 28 * 28 * 3)
        )
        self.assertEqual(
            expand_patches([PATCH, 17, PATCH], rgb),
            [200080, PATCH, PATCH, 200081, 17, 200080, PATCH, PATCH, PATCH, 200081],
        )
        for bad in (rgb[:-1], rgb + b"x", bytes(4)):
            with self.assertRaises(ValidationError):
                expand_patches([PATCH, PATCH], bad)
