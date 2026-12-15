"""Two Figure 1 alternatives for review; never overwrites the article's figure.

Run after blog_naive.py --summary --out results/blog/naive10.
"""
from make_revised_figures import HERE, methods_repeatability, repeatability_data, save


if __name__ == "__main__":
    data = repeatability_data()
    out = HERE / "revised-a-figure-1" / "alternatives"
    for examples, name in [(False, "runs"), (True, "cv-frameworks")]:
        for ext in ("svg", "png"):
            save(methods_repeatability(data, examples), out / f"figure-1-{name}.{ext}")
