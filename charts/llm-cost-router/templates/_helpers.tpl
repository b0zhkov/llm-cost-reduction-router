{{/*
Expand the name of the chart.
*/}}
{{- define "llm-cost-router.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" }}
{{- end }}

{{/*
Create a default fully qualified app name.
*/}}
{{- define "llm-cost-router.fullname" -}}
{{- if .Values.fullnameOverride }}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- $name := default .Chart.Name .Values.nameOverride }}
{{- if contains $name .Release.Name }}
{{- .Release.Name | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- printf "%s-%s" .Release.Name $name | trunc 63 | trimSuffix "-" }}
{{- end }}
{{- end }}
{{- end }}

{{/*
Chart name and version label.
*/}}
{{- define "llm-cost-router.chart" -}}
{{- printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" | trunc 63 | trimSuffix "-" }}
{{- end }}

{{/*
Common labels.
*/}}
{{- define "llm-cost-router.labels" -}}
helm.sh/chart: {{ include "llm-cost-router.chart" . }}
{{ include "llm-cost-router.selectorLabels" . }}
{{- if .Chart.AppVersion }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
{{- end }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end }}

{{/*
Selector labels shared by every object in the release.
*/}}
{{- define "llm-cost-router.selectorLabels" -}}
app.kubernetes.io/name: {{ include "llm-cost-router.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end }}

{{- define "llm-cost-router.gateway.fullname" -}}
{{- printf "%s-gateway" (include "llm-cost-router.fullname" .) | trunc 63 | trimSuffix "-" }}
{{- end }}

{{- define "llm-cost-router.router.fullname" -}}
{{- printf "%s-router" (include "llm-cost-router.fullname" .) | trunc 63 | trimSuffix "-" }}
{{- end }}

{{- define "llm-cost-router.canary.fullname" -}}
{{- printf "%s-router-canary" (include "llm-cost-router.fullname" .) | trunc 63 | trimSuffix "-" }}
{{- end }}

{{- define "llm-cost-router.redis.fullname" -}}
{{- printf "%s-redis" (include "llm-cost-router.fullname" .) | trunc 63 | trimSuffix "-" }}
{{- end }}

{{- define "llm-cost-router.training.fullname" -}}
{{- printf "%s-train" (include "llm-cost-router.fullname" .) | trunc 63 | trimSuffix "-" }}
{{- end }}

{{- define "llm-cost-router.gateway.selectorLabels" -}}
{{ include "llm-cost-router.selectorLabels" . }}
app.kubernetes.io/component: gateway
{{- end }}

{{- define "llm-cost-router.router.selectorLabels" -}}
{{ include "llm-cost-router.selectorLabels" . }}
app.kubernetes.io/component: router
{{- end }}

{{- define "llm-cost-router.canary.selectorLabels" -}}
{{ include "llm-cost-router.selectorLabels" . }}
app.kubernetes.io/component: router-canary
{{- end }}

{{- define "llm-cost-router.redis.selectorLabels" -}}
{{ include "llm-cost-router.selectorLabels" . }}
app.kubernetes.io/component: redis
{{- end }}

{{- define "llm-cost-router.training.selectorLabels" -}}
{{ include "llm-cost-router.selectorLabels" . }}
app.kubernetes.io/component: training
{{- end }}

{{/*
ServiceAccount name.
*/}}
{{- define "llm-cost-router.serviceAccountName" -}}
{{- if .Values.serviceAccount.create }}
{{- default (include "llm-cost-router.fullname" .) .Values.serviceAccount.name }}
{{- else }}
{{- default "default" .Values.serviceAccount.name }}
{{- end }}
{{- end }}

{{/*
Secret name for API keys.
*/}}
{{- define "llm-cost-router.secretName" -}}
{{- if .Values.secrets.existingSecret }}
{{- .Values.secrets.existingSecret }}
{{- else }}
{{- printf "%s-secrets" (include "llm-cost-router.fullname" .) }}
{{- end }}
{{- end }}

{{/*
True when a Secret should be mounted into the gateway.
*/}}
{{- define "llm-cost-router.secretEnabled" -}}
{{- if or .Values.secrets.existingSecret .Values.secrets.create }}
true
{{- end }}
{{- end }}

{{/*
In-cluster Redis URL when the chart Redis Deployment is enabled.
*/}}
{{- define "llm-cost-router.redisUrl" -}}
{{- if .Values.redis.enabled }}
{{- printf "redis://%s:%v/0" (include "llm-cost-router.redis.fullname" .) .Values.redis.service.port }}
{{- end }}
{{- end }}

{{/*
Primary router-service URL.
*/}}
{{- define "llm-cost-router.routerUrl" -}}
{{- printf "http://%s:%v" (include "llm-cost-router.router.fullname" .) .Values.router.service.port }}
{{- end }}

{{/*
Canary router-service URL when enabled.
*/}}
{{- define "llm-cost-router.canaryUrl" -}}
{{- if .Values.canary.enabled }}
{{- printf "http://%s:%v" (include "llm-cost-router.canary.fullname" .) .Values.router.service.port }}
{{- end }}
{{- end }}
