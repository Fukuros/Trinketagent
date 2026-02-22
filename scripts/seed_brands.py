"""Import brands from CSV into the database."""

import csv
import json
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.constants import load_config
from src.database import Database


def main():
    csv_path = Path("brands_seed.csv")
    if len(sys.argv) > 1:
        csv_path = Path(sys.argv[1])

    if not csv_path.exists():
        print(f"Error: CSV file not found: {csv_path}")
        sys.exit(1)

    config = load_config()
    db = Database(config)

    brands = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Parse products_owned from JSON string if present
            products = row.get("products_owned", "[]")
            try:
                if isinstance(products, str):
                    json.loads(products)  # Validate JSON
            except json.JSONDecodeError:
                products = json.dumps([products])

            brands.append(
                {
                    "name": row["name"],
                    "category": row.get("category", ""),
                    "contact_email": row["contact_email"],
                    "website": row.get("website", ""),
                    "products_owned": products,
                    "why_i_like_them": row.get("why_i_like_them", ""),
                    "notes": row.get("notes", ""),
                }
            )

    inserted = db.seed_brands(brands)
    total = len(brands)
    skipped = total - inserted

    print(f"Seed complete: {inserted} brands inserted, {skipped} duplicates skipped")
    print(f"Total brands in CSV: {total}")


if __name__ == "__main__":
    main()
