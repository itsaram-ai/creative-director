# Deploying to AWS (ECS Express Mode)

> Optional. The project is not deployed; nothing here is needed to run the
> pipeline, the API locally, the evals or CI.

**Why not App Runner:** App Runner is no longer open to new customers, and
AWS recommends Amazon ECS Express Mode instead
([AWS notice](https://docs.aws.amazon.com/apprunner/latest/dg/apprunner-availability-change.html)).
Express Mode takes a container image and gives back an HTTPS endpoint with
load balancing and autoscaling on Fargate, at no charge beyond the
resources it creates.

## What is automated
`.github/workflows/deploy-aws.yml` (manual trigger) builds the Docker image,
runs the container smoke test, and pushes it to Amazon ECR tagged with the
commit SHA and `latest`. It authenticates with GitHub OIDC, so no AWS keys
are stored in GitHub.

## One-time setup (you, in the AWS console)
1. **ECR repository** named `creative-director` in your region.
2. **IAM role for GitHub Actions** trusted by GitHub's OIDC provider
   (`token.actions.githubusercontent.com`) for this repository, with
   permission to push to that one ECR repository. Save its ARN as the
   repository secret `AWS_ROLE_ARN`, and set the repository variable
   `AWS_REGION` (for example `eu-west-2`).
3. **Anthropic API key** in AWS Secrets Manager (for example
   `creative-director/anthropic-api-key`).
4. Run the **Deploy to AWS** workflow once so the image exists in ECR.
5. **ECS Express Mode service**: in the ECS console, create an Express Mode
   service from the ECR image `creative-director:latest`, container port
   `8000`, health check path `/health`, and the environment variable
   `ANTHROPIC_API_KEY` taken from the Secrets Manager secret. Set a low
   maximum task count to cap spend.
6. Check `https://<your-endpoint>/health`, then `/docs`.

After that, each run of the workflow pushes a new image; update the service
to the new image tag (or `latest`) to roll it out.

## Why the deployed service needs an API key
Evals and CI can run on your Claude subscription, but a public service
can't: Anthropic's terms don't allow routing other people's requests through
Pro/Max credentials. For a free demo, set `CD_BACKEND=scripted` on the
service instead; it answers from the deterministic offline model and costs
nothing.

## Before sharing the URL
- The API has no authentication. Anyone with the URL can spend your
  Anthropic credit. Put it behind an API key check, or keep the URL private.
- Set an AWS budget alert and keep the maximum task count low.
- Runs are kept in memory, so they are lost on restart and not shared
  between tasks. Fine for a demo; a real deployment needs a store.

Steps 1-5 were written from AWS's documentation and have not been run from
this repository yet; adjust names if the console differs.
