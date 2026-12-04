#!/bin/bash
TOKEN=$(kubectl create token checkpoint-sa --duration=1h)
curl -sk -XPOST -H "Authorization: Bearer $TOKEN" https://localhost:10250/checkpoint/anhvt-cr/vscode-origin/trainer?timeout=600 -d '{}'
