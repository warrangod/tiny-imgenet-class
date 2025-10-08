# Upgrade Docker and Docker Compose

## Current Issue
Your system has docker-compose 1.25.0 which doesn't support modern GPU configurations.

## Recommended: Upgrade to Docker Compose V2

### Option 1: Install Docker Compose V2 (Recommended)

```bash
# Remove old docker-compose
sudo apt-get remove docker-compose

# Install Docker Compose V2 (as a Docker CLI plugin)
sudo apt-get update
sudo apt-get install docker-compose-plugin

# Verify installation
docker compose version
```

After this, use `docker compose` (without hyphen) instead of `docker-compose`:
```bash
docker compose build
docker compose up -d
```

### Option 2: Manual Install Docker Compose V2

```bash
# Download latest docker-compose
DOCKER_COMPOSE_VERSION=$(curl -s https://api.github.com/repos/docker/compose/releases/latest | grep 'tag_name' | cut -d\" -f4)
sudo curl -L "https://github.com/docker/compose/releases/download/${DOCKER_COMPOSE_VERSION}/docker-compose-$(uname -s)-$(uname -m)" -o /usr/local/bin/docker-compose

# Make executable
sudo chmod +x /usr/local/bin/docker-compose

# Verify
docker-compose --version
```

## Ensure NVIDIA Docker Runtime is Installed

```bash
# Check if nvidia-docker2 is installed
dpkg -l | grep nvidia-docker

# If not installed:
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | sudo tee /etc/apt/sources.list.d/nvidia-docker.list

sudo apt-get update
sudo apt-get install -y nvidia-docker2
sudo systemctl restart docker

# Test GPU support
docker run --rm --gpus all nvidia/cuda:11.8.0-base-ubuntu22.04 nvidia-smi
```

## After Upgrade

Update docker-compose.yml back to version 3.8 for better features:

```yaml
version: '3.8'

services:
  tiny-imagenet-trainer:
    # ... other config ...
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
```

Or use the simpler Docker Compose V2 syntax:

```yaml
services:
  tiny-imagenet-trainer:
    # ... other config ...
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
```
