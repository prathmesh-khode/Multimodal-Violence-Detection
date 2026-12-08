
with open(r'D:\integration_system\integration\models\ml_xgb\scaler.pkl', 'rb') as f:
    data = f.read()
declared_len = int.from_bytes(data[3:11], 'little')
actual_payload = len(data) - 11
print('declared frame length:', declared_len)
print('actual payload bytes: ', actual_payload)
print('match:', declared_len == actual_payload)