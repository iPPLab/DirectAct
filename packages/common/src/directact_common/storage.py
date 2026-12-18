"""Validate actual cloud locations without hardcoding a lab's bucket names."""

from urllib.parse import urlparse


def require_same_region(paths, expected_region):
    from google.cloud import storage

    buckets = {urlparse(path).netloc for path in paths if path.startswith("gs://")}
    client = storage.Client()
    for bucket in sorted(buckets):
        location = client.get_bucket(bucket).location.lower()
        if location != expected_region.lower():
            raise ValueError(f"gs://{bucket} is in {location}, but compute is in {expected_region}")
