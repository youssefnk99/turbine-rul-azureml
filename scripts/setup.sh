#!/usr/bin/env bash
# Create the Azure resources, load the data and connect GitHub.
# Made for Azure Cloud Shell, where az, terraform, gh and python are installed.
#
#   gh auth login --scopes workflow
#   bash scripts/setup.sh <prefix> <owner/repository> <email>
set -euo pipefail

PREFIX=${1:?prefix: 4 to 14 lowercase letters and digits}
REPO=${2:?owner/repository}
EMAIL=${3:?email for the budget alerts}
cd "$(dirname "$0")/.."

echo "1/4 Azure services"
for service in MachineLearningServices Storage KeyVault ContainerRegistry Insights \
  OperationalInsights Consumption Network ManagedIdentity Compute PolicyInsights Cdn; do
  az provider register --namespace "Microsoft.$service" --wait
done
az extension show --name ml --output none 2>/dev/null || az extension add --name ml --yes

echo "2/4 Resources (a few minutes)"
# The list of created resources is kept in Azure, so any machine can continue the work.
STATE_GROUP=rg-$PREFIX-state
STATE_ACCOUNT=st${PREFIX}state
az group create --name "$STATE_GROUP" --location canadacentral --output none
az storage account create --name "$STATE_ACCOUNT" --resource-group "$STATE_GROUP" \
  --location canadacentral --sku Standard_LRS --min-tls-version TLS1_2 \
  --allow-blob-public-access false --output none
az storage container create --name tfstate --account-name "$STATE_ACCOUNT" \
  --auth-mode key --output none

TF_VAR_subscription_id=$(az account show --query id -o tsv)
TF_VAR_budget_start=$(date -u +%Y-%m-01T00:00:00Z)
export TF_VAR_subscription_id TF_VAR_budget_start
# Names can be reused by someone else, ids cannot. GitHub signs its tokens with both.
TF_VAR_github_repository=$(gh api "repos/$REPO" \
  --jq '"\(.owner.login)@\(.owner.id)/\(.name)@\(.id)"')
export TF_VAR_github_repository TF_VAR_prefix=$PREFIX TF_VAR_alert_email=$EMAIL
terraform -chdir=infra init -input=false \
  -backend-config="resource_group_name=$STATE_GROUP" \
  -backend-config="storage_account_name=$STATE_ACCOUNT" \
  -backend-config="container_name=tfstate" \
  -backend-config="key=infra.tfstate"
terraform -chdir=infra apply -input=false -auto-approve

GROUP=$(terraform -chdir=infra output -raw AZURE_RESOURCE_GROUP)
WORKSPACE=$(terraform -chdir=infra output -raw AZURE_ML_WORKSPACE)

# Continues on the Azure side even if this shell is closed.
az ml workspace provision-network --name "$WORKSPACE" --resource-group "$GROUP" --no-wait

echo "3/4 Data"
python3 -m venv .venv
.venv/bin/pip install -q "pandas==2.2.3"
PYTHONPATH=src .venv/bin/python -m turbine_rul.data --batch-dir data/batch
load() {
  az ml data create --name "$1" --path "$2" --type uri_folder \
    --resource-group "$GROUP" --workspace-name "$WORKSPACE" --output none
}
load cmapss data/raw
load cmapss-batch-fd001 data/batch/fd001
load cmapss-batch-fd002 data/batch/fd002

echo "4/4 GitHub"
for environment in production monitoring; do
  gh api --method PUT "repos/$REPO/environments/$environment" --silent
  for name in AZURE_CLIENT_ID AZURE_TENANT_ID AZURE_SUBSCRIPTION_ID AZURE_RESOURCE_GROUP \
    AZURE_ML_WORKSPACE ENDPOINT_NAME; do
    gh variable set "$name" --repo "$REPO" --env "$environment" \
      --body "$(terraform -chdir=infra output -raw "$name")"
  done
done
echo "Ready. Wait for the network, up to 30 minutes, then:"
echo "gh workflow run release --repo $REPO -f fleets=FD001"
