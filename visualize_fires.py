import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt

from config import FIRES, PROCESSED_DIR, BASE_DIR, TARGET_CRS

OUTPUT_DIR = BASE_DIR / "results" / "maps"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

for fire in FIRES:

    folder = PROCESSED_DIR / fire["slug"]

    perimeter = gpd.read_file(
        folder / "perimeter.geojson"
    ).to_crs(TARGET_CRS)

    detections = pd.read_csv(
        folder / "detections.csv"
    )

    points = gpd.GeoDataFrame(
        detections,
        geometry=gpd.points_from_xy(
            detections["longitude"],
            detections["latitude"]
        ),
        crs=TARGET_CRS
    )

    polygon = perimeter.geometry.iloc[0]

    inside = points[
        points.geometry.intersects(polygon)
    ]

    outside = points[
        ~points.geometry.intersects(polygon)
    ]

    fig, ax = plt.subplots(figsize=(10, 8))

    perimeter.plot(
        ax=ax,
        facecolor="orange",
        edgecolor="black",
        alpha=0.25
    )

    outside.plot(
        ax=ax,
        color="gray",
        markersize=3,
        alpha=0.4,
        label="Zaznave zunaj poligona"
    )

    inside.plot(
        ax=ax,
        color="red",
        markersize=3,
        alpha=0.6,
        label="Zaznave znotraj poligona"
    )

    # Približamo območje požara
    minx, miny, maxx, maxy = perimeter.total_bounds

    margin = 0.1

    ax.set_xlim(minx - margin, maxx + margin)
    ax.set_ylim(miny - margin, maxy + margin)

    ax.set_title(
        f"{fire['name']}\n"
        f"Zaznave znotraj poligona: {len(inside)}"
    )

    ax.set_xlabel("Geografska dolžina")
    ax.set_ylabel("Geografska širina")
    ax.legend()
    ax.grid(alpha=0.2)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{fire['slug']}.png",
        dpi=300
    )

    plt.close(fig)

    print(f"Graf shranjen: {fire['slug']}.png")