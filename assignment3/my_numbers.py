"""Your own numbers for Part A (Problems 1 to 4). Runs on your laptop; no GPU, nothing is sent anywhere.

    python my_numbers.py you@example.com

Use the email you registered for the workshop with. The numbers come from a hash of it, so they are different for
almost every student, and your answers to Part A are your own.
"""
import hashlib
import sys


def numbers(email):
    h = hashlib.sha512(email.strip().lower().encode()).digest()
    u = lambda i, n: int.from_bytes(h[2 * i:2 * i + 2], "big") % n        # noqa: E731
    R = (64, 96, 128, 160, 176, 192, 224, 256)[u(0, 8)]
    T = (128, 256)[u(1, 2)]
    blockN = (112, 144, 160, 192, 208, 224)[u(4, 6)]
    d_tm, n_tm = (64, 96, 128, 160, 192, 256)[u(5, 6)], (64, 128)[u(6, 2)]
    tau = (1, 2, 3, 4)[u(7, 4)]
    s1 = [u(8 + i, 8) - 2 for i in range(4)]                              # scores of block 1, -2 to 5
    bump = (1, 2, 3, 4, 5, 6)[u(12, 6)]                                    # how far block 2's maximum rises
    s2 = [max(s1) + bump - u(13 + i, 6) for i in range(4)]
    s2[u(17, 4)] = max(s1) + bump
    v = [u(18 + i, 7) - 3 for i in range(8)]                               # one value column, -3 to 3
    xi, xf = u(26, 11) - 6, u(27, 99) + 1                                  # x = xi + xf/100 for the cubic
    return dict(R=R, T=T, j=u(2, 40), r=u(3, R), c=u(29, 128), blockN=blockN, d_tm=d_tm, n_tm=n_tm,
                lane=u(28, 128), tau=tau, scores=s1 + s2, v=v, x=round(xi + xf / 100, 2))


if __name__ == "__main__":
    if len(sys.argv) != 2 or "@" not in sys.argv[1]:
        sys.exit("usage: python my_numbers.py you@example.com")
    n = numbers(sys.argv[1])
    print(f"Your numbers for Part A ({sys.argv[1].strip().lower()}):\n")
    print(f"Problem 1  K tile of R = {n['R']} rows x d = 128 (BF16); T = {n['T']} loader threads for cp.async;")
    print(f"           tile index j = {n['j']}; element (row r, column c) = ({n['r']}, {n['c']}) of the tile")
    print(f"Problem 2  your key block: kBlockN = {n['blockN']}")
    print(f"Problem 3  head dimension d = {n['d_tm']}, key block n = {n['n_tm']}; query row {n['lane']} of the tile")
    print(f"Problem 4  tau = {n['tau']}")
    print(f"           scores, already in log2 units:  block 1 = {n['scores'][:4]}   block 2 = {n['scores'][4:]}")
    print(f"           values (one column of V):       block 1 = {n['v'][:4]}   block 2 = {n['v'][4:]}")
    print(f"           x for the cubic exp2 = {n['x']}")
