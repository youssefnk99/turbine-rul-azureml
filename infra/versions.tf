terraform {
  required_version = ">= 1.6"

  # The state lives in Azure. The setup script creates the storage and gives its name.
  backend "azurerm" {}

  required_providers {
    azurerm = {
      source  = "hashicorp/azurerm"
      version = "~> 5.16"
    }
  }
}

provider "azurerm" {
  subscription_id = var.subscription_id
  features {}
}
