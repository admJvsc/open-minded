output "alb_dns_name" {
  value = aws_lb.eeg.dns_name
}

output "embed_url" {
  value = "http://${aws_lb.eeg.dns_name}/embed"
}

output "ec2_public_ip" {
  value = aws_instance.eeg.public_ip
}