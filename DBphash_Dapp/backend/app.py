from flask import Flask, request, jsonify
from flask_cors import CORS
import cv2
import numpy as np
import tempfile
import os

from metrics_logger import log_metrics
from dbphash_utils import compute_dbhash, hash_to_bytes32
from similarity_utils import similarity_score, is_duplicate
from web3_utils import registry_contract, logger_contract, send_transaction
from ipfs_utils import upload_to_ipfs
from config import THRESHOLD
app = Flask(__name__)
CORS(app)


# ==============================
# REGISTER IMAGE
# ==============================
@app.route("/register", methods=["POST"])
def register_image():

    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]

    temp = tempfile.NamedTemporaryFile(delete=False)
    file.save(temp.name)
    temp.close()

    try:
        img = cv2.imread(temp.name)

        if img is None:
            return jsonify({"error": "Invalid image file"}), 400

        # Compute DBpHash
        hash_vector, components = compute_dbhash(img)
        hash_hex = hash_to_bytes32(hash_vector)

        # 1️⃣ Exact duplicate check (O(1))
        is_registered = registry_contract.functions.isRegistered(hash_hex).call()

        if is_registered:
            return jsonify({
                "status": "duplicate",
                "message": "Image already registered (exact match)"
            }), 400

        # 2️⃣ Similarity-based duplicate detection
        existing_hashes = registry_contract.functions.getAllHashes().call()

        for h in existing_hashes:

            # Convert bytes32 → binary vector
            bin_string = bin(
                int.from_bytes(h, byteorder="big")
            )[2:].zfill(len(hash_vector))

            stored_vector = np.array(list(map(int, bin_string)))

            mid_len = len(components["mid"])
            stored_mid = stored_vector[:mid_len]
            stored_high = stored_vector[mid_len:]

            score = similarity_score(
                components["mid"],
                components["high"],
                stored_mid,
                stored_high
            )

            if score >= THRESHOLD:
                return jsonify({
                    "status": "duplicate",
                    "similarity": score,
                    "message": "Similar image already registered"
                }), 400

        # 3️⃣ Upload to IPFS
        cid = upload_to_ipfs(temp.name)

        # 4️⃣ Register on blockchain
        result = send_transaction(
            registry_contract.functions.registerImage(hash_hex, cid)
        )

        log_metrics(
            operation="registerImage",
            gas_used=result["gas_used"],
            latency=result["latency"],
            block_number=result["block_number"]
        )

        return jsonify({
            "status": "registered",
            "hash": hash_hex,
            "cid": cid,
            "tx_hash": result["tx_hash"],
            "gas_used": result["gas_used"],
            "latency": result["latency"]
            })

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500

    finally:
        if os.path.exists(temp.name):
            os.unlink(temp.name)

# ==============================
# VERIFY IMAGE
# ==============================
@app.route("/verify", methods=["POST"])
def verify_image():

    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]

    temp = tempfile.NamedTemporaryFile(delete=False)
    file.save(temp.name)
    temp.close()

    try:
        img = cv2.imread(temp.name)

        if img is None:
            return jsonify({"error": "Invalid image file"}), 400

        hash_vector, components = compute_dbhash(img)

        existing_hashes = registry_contract.functions.getAllHashes().call()

        best_score = 0
        matched_hash = None

        for h in existing_hashes:

            # Convert bytes32 (HexBytes) → integer
            bin_string = bin(int.from_bytes(h, byteorder="big"))[2:].zfill(len(hash_vector))

            stored_vector = np.array(list(map(int, bin_string)))

            mid_len = len(components["mid"])
            stored_mid = stored_vector[:mid_len]
            stored_high = stored_vector[mid_len:]

            score = similarity_score(
                components["mid"],
                components["high"],
                stored_mid,
                stored_high
            )

            if score > best_score:
                best_score = score
                matched_hash = "0x" + h.hex()  # convert to hex string for logging
                


        accepted = bool(is_duplicate(best_score))
       
        result = send_transaction(
            logger_contract.functions.logVerification(
                hash_to_bytes32(hash_vector),
                matched_hash if matched_hash else "0x" + "0"*64,
                int(best_score * 1000),
                accepted
            )
        )

        log_metrics(
            operation="logVerification",
            gas_used=result["gas_used"],
            latency=result["latency"],
            block_number=result["block_number"]
        )

        return jsonify({
            "similarity": best_score,
            "accepted": accepted,
            "tx_hash": result["tx_hash"],
            "gas_used": result["gas_used"],
            "latency": result["latency"]
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500

    finally:
        if os.path.exists(temp.name):
            os.unlink(temp.name)


# ==============================
# HEALTH CHECK
# ==============================
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "Backend running"})

def get_storage_stats():
    total_hashes = registry_contract.functions.getAllHashes().call()
    return len(total_hashes)

# ==============================
# MAIN
# ==============================
if __name__ == "__main__":
    app.run(debug=True)
