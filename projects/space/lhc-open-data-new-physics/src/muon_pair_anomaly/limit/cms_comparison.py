"""Put the two observed limits beside CMS's 13 TeV ones, in CMS's quantity. Ours bound s(H->XX) B(XX->2mu2j), and
B(XX->2mu2j) = 2 B(X->mumu) B(X->jj), so with B(X->jj) near 1 each halves to a limit on s(H->XX) B(X->mumu). CMS's
ranges are its observed limits at ctau of 10-31.6 cm (HEPData 10.17182/hepdata.129518 v2, Figures 14 and 15)."""

LIMITS = {
    "mH125 mX20": (60.8, (0.41, 0.87)),
    "mH200 mX50": (79.5, (0.15, 0.27)),
}  # fb: ours on s B(XX->2mu2j), CMS's on s B(X->mumu)
PAIRINGS = 2  # either X can be the one that decays to muons


def main() -> None:
    """Print each limit in CMS's quantity and its ratio to CMS's range."""
    for name, (ours, (low, high)) in LIMITS.items():
        converted = ours / PAIRINGS
        print(f"{name}: {ours} fb on s B(XX->2mu2j) = {converted:.1f} fb on s B(X->mumu); CMS {low}-{high} fb, "
              f"{converted / high:.0f} to {converted / low:.0f} times lower")  # fmt: skip


if __name__ == "__main__":
    main()
