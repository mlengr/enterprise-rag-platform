---
title: Data Retention and Privacy Standard
department: security
access: restricted
---
# Data Retention and Privacy Standard

## Retention periods
Application logs are retained for 90 days. Audit logs are retained for 7 years to meet compliance requirements. Customer support tickets are retained for 3 years after the ticket is closed.

## Personal data
Personal data must be encrypted at rest using AES-256 and in transit using TLS 1.2 or higher. Production personal data must never be copied into development or test environments; use the synthetic data generator instead.

## Deletion requests
Customer data deletion requests must be completed within 30 days. The privacy team tracks every request in the deletion register and confirms completion to the customer in writing.
