variable "aws_region" {
  type        = string
  default     = "eu-north-1"
  description = "Region AWS"
}

variable "project_name" {
  type        = string
  default     = "eeg-widget"
}

variable "instance_type" {
  type        = string
  default     = "t3.micro"
}

variable "key_name" {
  type        = string
  default     = ""
  description = "Opcjonalna nazwa klucza SSH w AWS"
}

variable "ssh_cidr" {
  type        = string
  default     = "0.0.0.0/0"
  description = "Zakres IP dla SSH"
}

variable "repo_url" {
  type        = string
  default     = "https://github.com/admJvsc/open-minded.git"
  description = "repozytorium projektu"
}

variable "alert_email" { type = string }

