
import json

from config import (
    RESOLUTIONS,
    RANDOM_SEED,
    GRID_DIR,
    OUTPUT_DIR
)

from grids import main as generate_grids
from verification import main as run_verification


def main():

    print("WEEK 02 PREPROCESSING")
    print("---------------------")

    print("\n1. Generating comparison grids...")
    generate_grids()

    print("\n2. Running verification...")
    run_verification()

    parameters = {
        "resolutions": RESOLUTIONS,
        "random_seed": RANDOM_SEED,
        "normalization": "pixel / 255",
        "percentile_limits": [0.5, 99.5],
        "clahe_clip_limit": 1.5,
        "clahe_tile_grid": 8
    }

    with open(
        OUTPUT_DIR / "preprocessing_params.json",
        "w"
    ) as file:

        json.dump(parameters, file, indent=4)

    print("\nWeek 02 pipeline completed.")


if __name__ == "__main__":
    main()
