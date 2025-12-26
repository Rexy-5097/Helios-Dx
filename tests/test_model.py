
import sys
import os
import torch
import traceback

# Add src to python path so we can import modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.models.hybrid import ResearchHybridModel

def test_model_pipeline():
    print("TEST: Starting Model Verification...")
    
    try:
        # 1. Instantiate Model
        model = ResearchHybridModel()
        model.eval() # Optional, but we test gradients so maybe train mode? 
        # Gradients are needed for backward, so keep in train mode default or explicit train()
        model.train()
        
        print("TEST: Model instantiated successfully.")
        
        # 2. Dummy Input
        # Shape (2, 3, 224, 224)
        input_tensor = torch.randn(2, 3, 224, 224)
        print(f"TEST: Input shape: {input_tensor.shape}")
        
        # 3. Forward Pass
        output = model(input_tensor)
        print(f"TEST: Output shape: {output.shape}")
        
        # Assert Output Shape (2, 2)
        if output.shape != (2, 2):
            raise AssertionError(f"Output shape mismatch. Expected (2, 2), got {output.shape}")
            
        # 4. Backward Pass
        dummy_loss = output.sum()
        print("TEST: Computing gradients...")
        dummy_loss.backward()
        
        # 5. Check Gradients
        
        # A. Bottleneck Parameters (Should have grad)
        bottleneck_grads = [p.grad for p in model.bottleneck.parameters() if p.requires_grad]
        if not bottleneck_grads or any(g is None for g in bottleneck_grads):
            raise AssertionError("Bottleneck gradients are missing!")
        print("TEST: Bottleneck gradients confirmed.")
            
        # B. Quantum Layer Parameters (Should have grad)
        # quantum_layer parameters are 'weights'
        q_grads = [p.grad for p in model.quantum_layer.parameters()]
        if not q_grads or any(g is None for g in q_grads):
             raise AssertionError("Quantum layer gradients are missing!")
        print("TEST: Quantum Layer gradients confirmed.")

        # C. Classifier Parameters (Should have grad)
        cls_grads = [p.grad for p in model.classifier_head.parameters()]
        if not cls_grads or any(g is None for g in cls_grads):
             raise AssertionError("Classifier gradients are missing!")
        print("TEST: Classifier gradients confirmed.")
             
        # D. ConvNeXt Parameters (Should NOT have grad check, i.e. requires_grad False means .grad might be None or not updated)
        # We asserted explicitly freeze ALL parameters.
        # But we also asserted requires_grad == False.
        
        for name, param in model.backbone.named_parameters():
            if param.requires_grad:
                raise AssertionError(f"Backbone parameter {name} has requires_grad=True!")
            # .grad should be None for non-leaf tensor with requires_grad=False or unused
            if param.grad is not None:
                # Technically it shouldn't have grad if requires_grad=False.
                pass
        
        print("TEST: Backbone parameters frozen confirmed.")

    except Exception as e:
        print("\n" + "="*30)
        print("FAIL: Model Verification Failed")
        print("="*30)
        traceback.print_exc()
        sys.exit(1)

    print("\n" + "="*30)
    print("✅ Hybrid Forward + Backward Pass Successful")
    print("="*30)

if __name__ == "__main__":
    test_model_pipeline()
