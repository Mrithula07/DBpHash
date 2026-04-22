import hre from "hardhat";

async function main() {
  const Registry = await hre.ethers.getContractFactory("DBphashRegistry");
  const registry = await Registry.deploy();
  await registry.waitForDeployment();

  console.log("DBphashRegistry deployed to:", await registry.getAddress());

  const Logger = await hre.ethers.getContractFactory("VerificationLogger");
  const logger = await Logger.deploy();
  await logger.waitForDeployment();

  console.log("VerificationLogger deployed to:", await logger.getAddress());
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
