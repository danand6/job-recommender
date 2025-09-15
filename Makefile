REGION ?= us-east-1
REPO   ?= reco-service
ACCOUNT_ID := $(shell aws sts get-caller-identity --query Account --output text)
IMAGE := $(ACCOUNT_ID).dkr.ecr.$(REGION).amazonaws.com/$(REPO)

build:
	docker build -t reco:local .

run:
	docker run --rm -p 8080:8080 reco:local

push:
	aws ecr create-repository --repository-name $(REPO) || true
	aws ecr get-login-password --region $(REGION) | docker login --username AWS --password-stdin $(ACCOUNT_ID).dkr.ecr.$(REGION).amazonaws.com
	docker tag reco:local $(IMAGE):latest
	docker push $(IMAGE):latest
