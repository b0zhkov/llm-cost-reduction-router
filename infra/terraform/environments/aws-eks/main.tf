locals {
  chart_path  = abspath(var.chart_path)
  values_file = abspath(var.values_file)

  public_subnets = [
    for index, az in var.availability_zones :
    cidrsubnet(var.vpc_cidr, 4, index)
  ]
  private_subnets = [
    for index, az in var.availability_zones :
    cidrsubnet(var.vpc_cidr, 4, index + 8)
  ]

  gpu_node_groups = var.enable_gpu_node_group ? {
    gpu = {
      ami_type       = "AL2023_x86_64_NVIDIA"
      instance_types = var.gpu_instance_types
      min_size       = 0
      max_size       = 4
      desired_size   = var.gpu_desired_size
      labels = {
        workload         = "local-llm"
        "nvidia.com/gpu" = "true"
      }
      taints = {
        gpu = {
          key    = "nvidia.com/gpu"
          value  = "true"
          effect = "NO_SCHEDULE"
        }
      }
    }
  } : {}
}

provider "aws" {
  region = var.aws_region
}

module "vpc" {
  source  = "terraform-aws-modules/vpc/aws"
  version = "6.9.0"

  name = "${var.cluster_name}-vpc"
  cidr = var.vpc_cidr

  azs             = var.availability_zones
  private_subnets = local.private_subnets
  public_subnets  = local.public_subnets

  enable_nat_gateway   = true
  single_nat_gateway   = true
  enable_dns_hostnames = true
  enable_dns_support   = true

  public_subnet_tags = {
    "kubernetes.io/role/elb" = 1
  }
  private_subnet_tags = {
    "kubernetes.io/role/internal-elb" = 1
  }

  tags = var.tags
}

module "eks" {
  source  = "terraform-aws-modules/eks/aws"
  version = "21.31.0"

  name               = var.cluster_name
  kubernetes_version = var.kubernetes_version

  endpoint_public_access                   = true
  enable_cluster_creator_admin_permissions = true

  vpc_id     = module.vpc.vpc_id
  subnet_ids = module.vpc.private_subnets

  eks_managed_node_groups = merge(
    {
      cpu = {
        ami_type       = "AL2023_x86_64_STANDARD"
        instance_types = var.cpu_instance_types
        min_size       = var.cpu_min_size
        max_size       = var.cpu_max_size
        desired_size   = var.cpu_desired_size
        labels = {
          workload = "serving"
        }
      }
    },
    local.gpu_node_groups,
  )

  tags = var.tags
}

data "aws_eks_cluster_auth" "this" {
  name = module.eks.cluster_name
}

provider "kubernetes" {
  host                   = module.eks.cluster_endpoint
  cluster_ca_certificate = base64decode(module.eks.cluster_certificate_authority_data)
  token                  = data.aws_eks_cluster_auth.this.token
}

provider "helm" {
  kubernetes = {
    host                   = module.eks.cluster_endpoint
    cluster_ca_certificate = base64decode(module.eks.cluster_certificate_authority_data)
    token                  = data.aws_eks_cluster_auth.this.token
  }
}

module "helm_release" {
  source = "../../modules/helm-release"

  namespace    = var.namespace
  release_name = var.release_name
  chart_path   = local.chart_path
  values_files = [local.values_file]
  labels = {
    environment = "aws-eks"
  }

  depends_on = [module.eks]
}
