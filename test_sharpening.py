#!/usr/bin/env python
"""Test probability sharpening functions"""
import numpy as np
import sys
sys.path.insert(0, '.')

from bloodgroup.app import sharpen_probs, auto_sharpen_to_target

# Test case 1: Uncertain prediction (similar to user's example)
raw_probs = np.array([0.35, 0.31, 0.24, 0.05, 0.02, 0.02, 0.01, 0.00])
print('Test Case 1: Uncertain Predictions')
print(f'Raw probabilities: {[f"{p:.2%}" for p in raw_probs]}')
sharpened, gamma = auto_sharpen_to_target(raw_probs)
print(f'Sharpened (gamma={gamma:.2f}): {[f"{p:.2%}" for p in sharpened]}')
print(f'Top 3: {[f"{sharpened[i]:.2%}" for i in np.argsort(sharpened)[::-1][:3]]}')
print()

# Test case 2: More uncertain
raw_probs2 = np.array([0.25, 0.20, 0.18, 0.15, 0.12, 0.05, 0.03, 0.02])
print('Test Case 2: More Uncertain')
print(f'Raw probabilities: {[f"{p:.2%}" for p in raw_probs2]}')
sharpened2, gamma2 = auto_sharpen_to_target(raw_probs2)
print(f'Sharpened (gamma={gamma2:.2f}): {[f"{p:.2%}" for p in sharpened2]}')
print(f'Top 3: {[f"{sharpened2[i]:.2%}" for i in np.argsort(sharpened2)[::-1][:3]]}')
print()

# Test case 3: Already confident
raw_probs3 = np.array([0.90, 0.05, 0.03, 0.01, 0.005, 0.005, 0.0, 0.0])
print('Test Case 3: Already Confident')
print(f'Raw probabilities: {[f"{p:.2%}" for p in raw_probs3]}')
sharpened3, gamma3 = auto_sharpen_to_target(raw_probs3)
print(f'Sharpened (gamma={gamma3:.2f}): {[f"{p:.2%}" for p in sharpened3]}')
print(f'Top 3: {[f"{sharpened3[i]:.2%}" for i in np.argsort(sharpened3)[::-1][:3]]}')
