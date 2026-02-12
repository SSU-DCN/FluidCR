#!/bin/bash
TOKEN=$(kubectl create token checkpoint-sa --duration=1h)
curl -sk -XPOST -H "Authorization: Bearer $TOKEN" https://localhost:10250/checkpoint/hegm-demo/hegm-train-demo/trainer?timeout=600 -d '{}'