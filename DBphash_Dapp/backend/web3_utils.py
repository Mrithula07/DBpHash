import json
from web3 import Web3
from config import RPC_URL, REGISTRY_ADDRESS, LOGGER_ADDRESS, PRIVATE_KEY, ACCOUNT_ADDRESS

# Connect to local blockchain
w3 = Web3(Web3.HTTPProvider(RPC_URL))

if not w3.is_connected():
    raise Exception("Web3 connection failed")

# Load ABIs
with open("../artifacts/contracts/DBphashRegistry.sol/DBphashRegistry.json") as f:
    registry_abi = json.load(f)["abi"]

with open("../artifacts/contracts/VerificationLogger.sol/VerificationLogger.json") as f:
    logger_abi = json.load(f)["abi"]

# Create contract instances
registry_contract = w3.eth.contract(
    address=REGISTRY_ADDRESS,
    abi=registry_abi
)

logger_contract = w3.eth.contract(
    address=LOGGER_ADDRESS,
    abi=logger_abi
)

import time

def send_transaction(function_call):

    nonce = w3.eth.get_transaction_count(ACCOUNT_ADDRESS)

    tx = function_call.build_transaction({
        "from": ACCOUNT_ADDRESS,
        "nonce": nonce,
        "gas": 3000000,
        "gasPrice": w3.to_wei("10", "gwei"),
        "chainId": 31337
    })

    signed_tx = w3.eth.account.sign_transaction(tx, PRIVATE_KEY)

    # ⏱ Start timer
    start_time = time.time()

    tx_hash = w3.eth.send_raw_transaction(signed_tx.raw_transaction)

    # Wait for receipt
    receipt = w3.eth.wait_for_transaction_receipt(tx_hash)

    # ⏱ End timer
    end_time = time.time()

    latency = end_time - start_time
    gas_used = receipt.gasUsed

    return {
        "tx_hash": w3.to_hex(tx_hash),
        "gas_used": gas_used,
        "latency": latency,
        "block_number": receipt.blockNumber
    }
