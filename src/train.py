from datetime import datetime
import torch


def train_model(device, model, train_loader, train_ds, val_loader, loss_function, optimizer, early_stopper):
    total_time = 0
    max_epochs = 1
    val_interval = 1 
    print_interval = 20
    epoch_loss_values = []
    losses_validation = []

    for epoch in range(max_epochs):
        start_time = datetime.now()
        print("-" * 10)
        print(f"epoch {epoch + 1}/{max_epochs}")
        model.train() 
        epoch_loss = 0
        step = 0
        
        for batch_data in train_loader:
            step += 1
            inputs, labels = (
                batch_data["image"].to(device),
                batch_data["label"].to(device),
            )
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = loss_function(outputs, labels)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            if (epoch) % print_interval == 0:
                print(f"{step}/{len(train_ds) // train_loader.batch_size}, " f"train_loss: {loss.item():.4f}")
        
        actual_time = datetime.now() - start_time
        print(f"time to train this epoch: {actual_time}")
        total_time += actual_time.total_seconds()
        epoch_loss /= step
        epoch_loss_values.append(epoch_loss)
        print(f"epoch {epoch + 1} average loss: {epoch_loss:.4f}")
        

        if (epoch + 1) % val_interval == 0:
            model.eval()
            with torch.no_grad():
                loss_val = 0
                for val_data in val_loader:
                    val_inputs, val_labels = (
                        val_data["image"].to(device),
                        val_data["label"].to(device),
                    )
                    outputs = model(val_inputs)
                    loss_val = loss_function(outputs, val_labels).item()
                
                loss_val_avg = loss_val / val_loader.batch_size
                losses_validation.append(loss_val_avg)
                print(f"validation average loss: {loss_val_avg:.4f}")
                if early_stopper.early_stop(loss_val_avg):
                    print("early stopped!")
                    break
    return model