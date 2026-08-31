#!/bin/bash
TOKEN=$(kubectl create token checkpoint-sa --duration=1h)
curl -sk -XPOST -H "Authorization: Bearer $TOKEN" https://localhost:10250/checkpoint/anhvt-dcn-ssu-ac-kr/coder-anhvt-anhvt-vscode/dev?timeout=600 -d '{}'
