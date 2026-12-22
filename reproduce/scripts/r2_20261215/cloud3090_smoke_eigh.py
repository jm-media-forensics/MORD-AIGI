import time

import torch


def main():
    n = 64 * 56 * 56
    torch.manual_seed(7)
    x = torch.randn(n, 3, 3, device="cuda", dtype=torch.float32)
    cov = x.transpose(-1, -2) @ x
    del x
    for lib in ("cusolver", "magma"):
        torch.backends.cuda.preferred_linalg_library(lib)
        t = time.monotonic()
        try:
            eigenvalues, eigenvectors = torch.linalg.eigh(cov)
            torch.cuda.synchronize()
            print(lib, "OK", torch.isfinite(eigenvalues).all().item(),
                  torch.isfinite(eigenvectors).all().item(),
                  f"seconds={time.monotonic() - t:.2f}", flush=True)
        except Exception as e:
            print(lib, "ERROR", type(e).__name__, str(e)[:180], flush=True)


if __name__ == "__main__":
    main()
