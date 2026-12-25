import tempfile
import unittest
from pathlib import Path

import numpy as np

from plot_muram_field_histograms import field_distributions, read_magnetic_slice


class MuramFieldHistogramsTests(unittest.TestCase):
    def test_reads_magnetic_planes_in_gauss(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "slice"
            data = np.arange(8 * 2 * 3, dtype="<f4").reshape(8, 2, 3)
            with path.open("wb") as stream:
                np.array([8, 3, 2, 12.5], dtype="<f4").tofile(stream)
                data.tofile(stream)
            field, shape, time = read_magnetic_slice(path)
            np.testing.assert_allclose(field, data[5:8] * np.sqrt(4 * np.pi), rtol=1e-7)
            self.assertEqual(shape, (3, 2))
            self.assertEqual(time, 12.5)
            with path.open("r+b") as stream:
                stream.truncate(path.stat().st_size - 4)
            with self.assertRaisesRegex(ValueError, "expected .* bytes"):
                read_magnetic_slice(path)

    def test_angles_use_vertical_x_and_exclude_undefined_directions(self):
        field = np.array([[1., 0., -1., 0., 0.],
                          [0., 1., 0., 0., 0.],
                          [0., 0., 0., 1., 0.]])
        strength, vertical, theta, chi = field_distributions(field)
        np.testing.assert_array_equal(strength, [1., 1., 1., 1., 0.])
        np.testing.assert_array_equal(vertical, [1., 0., -1., 0., 0.])
        np.testing.assert_allclose(theta, [0., 90., 180., 90.])
        np.testing.assert_allclose(chi, [0., 90.])


if __name__ == "__main__":
    unittest.main()
