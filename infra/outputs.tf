# Values the setup script copies into the GitHub environments

output "AZURE_CLIENT_ID" {
  value = azurerm_user_assigned_identity.github.client_id
}

output "AZURE_TENANT_ID" {
  value = data.azurerm_client_config.current.tenant_id
}

output "AZURE_SUBSCRIPTION_ID" {
  value = var.subscription_id
}

output "AZURE_RESOURCE_GROUP" {
  value = azurerm_resource_group.main.name
}

output "AZURE_ML_WORKSPACE" {
  value = azurerm_machine_learning_workspace.main.name
}

output "ENDPOINT_NAME" {
  value = "rul-${var.prefix}"
}
