variable "subscription_id" {
  type = string
}

variable "location" {
  type    = string
  default = "canadacentral"
}

variable "prefix" {
  type        = string
  description = "Short name, lowercase letters and digits, unique in Azure"
  validation {
    condition     = can(regex("^[a-z][a-z0-9]{3,13}$", var.prefix))
    error_message = "4 to 14 lowercase letters and digits, starting with a letter."
  }
}

variable "github_repository" {
  type        = string
  description = "Repository allowed to deploy, with the permanent ids GitHub puts in its tokens"
  validation {
    condition     = can(regex("^[^/@]+@[0-9]+/[^/@]+@[0-9]+$", var.github_repository))
    error_message = "Expected owner@owner_id/repository@repository_id."
  }
}

variable "monthly_budget" {
  type    = number
  default = 100
}

variable "budget_start" {
  type        = string
  description = "First day of the current month, for example 2027-01-01T00:00:00Z"
}

variable "alert_email" {
  type = string
}
