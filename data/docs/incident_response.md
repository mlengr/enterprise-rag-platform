---
title: Incident Response Runbook
department: engineering
access: internal
---
# Incident Response Runbook

## Severity levels
A SEV1 incident is a full outage of a customer-facing service or confirmed data loss. A SEV2 incident is a major degradation affecting more than 10 percent of customers. A SEV3 incident is a minor degradation with a known workaround.

## Response targets
The on-call engineer must acknowledge a SEV1 page within 5 minutes and open an incident channel within 15 minutes. SEV2 pages must be acknowledged within 15 minutes. SEV3 issues are handled during business hours.

## Roles
Every SEV1 and SEV2 incident has an Incident Commander who coordinates the response and a Communications Lead who posts customer updates on the status page every 30 minutes. The Incident Commander is the only person who can declare the incident resolved.

## Postmortems
A blameless postmortem is required for every SEV1 and SEV2 incident. The postmortem document must be published within 5 business days and must list root cause, timeline, impact, and action items with owners.
