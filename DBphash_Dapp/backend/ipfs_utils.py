import requests
import os

IPFS_API_URL = "http://127.0.0.1:5001/api/v0/add"


def upload_to_ipfs(file_path):
    """
    Upload file to local IPFS node via HTTP API.
    Returns CID string.
    """

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"{file_path} does not exist")

    with open(file_path, "rb") as f:
        response = requests.post(
            IPFS_API_URL,
            files={"file": f}
        )

    if response.status_code != 200:
        raise Exception(f"IPFS upload failed: {response.text}")

    result = response.json()
    return result["Hash"]
