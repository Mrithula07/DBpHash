// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

contract VerificationLogger {

    struct Verification {
        bytes32 submittedHash;
        bytes32 matchedHash;
        uint256 similarityScore;
        bool accepted;
        uint256 timestamp;
    }

    Verification[] public logs;

    event VerificationLogged(
        bytes32 indexed submittedHash,
        bytes32 indexed matchedHash,
        uint256 similarityScore,
        bool accepted,
        uint256 timestamp
    );

    function logVerification(
        bytes32 _submittedHash,
        bytes32 _matchedHash,
        uint256 _similarityScore,
        bool _accepted
    ) public {

        logs.push(
            Verification(
                _submittedHash,
                _matchedHash,
                _similarityScore,
                _accepted,
                block.timestamp
            )
        );

        emit VerificationLogged(
            _submittedHash,
            _matchedHash,
            _similarityScore,
            _accepted,
            block.timestamp
        );
    }

    function getLogsCount() public view returns (uint256) {
        return logs.length;
    }
}
