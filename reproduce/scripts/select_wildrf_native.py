"""select_wildrf_independent.py with the native-crop validation preprocessing (ufd_ci.TF:
tile + center crop, no resize), for branches trained on native crops."""
import select_wildrf_independent as S
from ufd_ci import TF

_init = S.Validation.__init__


def _native_init(self, root):
    _init(self, root)
    self.tf = TF


S.Validation.__init__ = _native_init

if __name__ == "__main__":
    S.main()
