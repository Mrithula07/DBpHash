from web3_utils import registry_contract

hashes = registry_contract.functions.getAllHashes().call()
print("Registered hashes:", hashes)
