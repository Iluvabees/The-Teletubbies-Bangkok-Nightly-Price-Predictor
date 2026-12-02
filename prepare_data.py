from pathlib import Path
import pandas as pd

SOURCE_URL = 'https://data.insideairbnb.com/thailand/central-thailand/bangkok/2026-09-22/data/listings.csv.gz'
SAFE_COLS = ['price','neighbourhood_cleansed','room_type','property_type','accommodates','bedrooms','beds','bathrooms_text','minimum_nights']
source = Path('listings.csv.gz')
if not source.exists():
    source = SOURCE_URL
frame = pd.read_csv(source, compression='gzip', usecols=SAFE_COLS, low_memory=False)
frame[SAFE_COLS].to_csv('ICT336_131_Data.csv', index=False)
print(f'Saved {len(frame):,} rows and {len(SAFE_COLS)} columns to ICT336_131_Data.csv (keep local).')
