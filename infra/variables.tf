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
  description = "owner/repository allowed to deploy"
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
