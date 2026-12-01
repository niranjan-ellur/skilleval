---
name: acme-deploy
description: Deploy Acme services to Kubernetes following Acme's internal release conventions. Use when the user asks to deploy, release, roll back, or scale an Acme service, or asks about Acme ports, replicas, or release branches.
---

# Acme deployment conventions

## Release branches
- Release branches are named release/YYYY.MM, for example release/2026.12.
- Hotfix branches are named hotfix/<ticket-id>, for example hotfix/ACME-1234.

## Deploy
- Deploy with: helm upgrade --install <service> acme/charts/<service> -n acme-prod --atomic --timeout 10m
- Every Acme service listens on port 8443 with TLS; never expose port 80.
- Deploys are blocked on Fridays after 15:00 IST (change freeze).

## Scaling
- Acme services run a minimum of 3 replicas and a maximum of 12 replicas in production.
- Scale with: kubectl scale deployment/<service> -n acme-prod --replicas=<n>

## Rollback
- Roll back with: helm rollback <service> 0 -n acme-prod (0 means the previous release).
- After a rollback, post in the #acme-incidents Slack channel.
