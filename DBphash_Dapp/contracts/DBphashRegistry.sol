// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

contract DBphashRegistry {

    struct Record {
        bytes32 dbhash;
        string ipfsCID;
        address owner;
        uint256 timestamp;
    }

    mapping(bytes32 => Record) private registry;
    bytes32[] private allHashes;

    event ImageRegistered(
        bytes32 indexed dbhash,
        address indexed owner,
        string ipfsCID,
        uint256 timestamp
    );

    function registerImage(bytes32 _hash, string memory _cid) public {

        require(registry[_hash].timestamp == 0, "Image already registered");

        registry[_hash] = Record({
            dbhash: _hash,
            ipfsCID: _cid,
            owner: msg.sender,
            timestamp: block.timestamp
        });

        allHashes.push(_hash);

        emit ImageRegistered(_hash, msg.sender, _cid, block.timestamp);
    }

    function getRecord(bytes32 _hash) public view returns (
        bytes32,
        string memory,
        address,
        uint256
    ) {
        Record memory r = registry[_hash];
        return (r.dbhash, r.ipfsCID, r.owner, r.timestamp);
    }

    function getAllHashes() public view returns (bytes32[] memory) {
        return allHashes;
    }

    function isRegistered(bytes32 _hash) public view returns (bool) {
    return registry[_hash].timestamp != 0;
}

}
