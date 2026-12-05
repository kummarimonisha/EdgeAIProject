"""Training loops: standard supervised training and knowledge distillation."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def train_supervised(model, train_loader, test_loader, epochs=15, lr=0.05, device="cpu",
                     evaluate_fn=None, log_prefix="train"):
    """Train a model with SGD + cosine schedule on cross-entropy loss."""
    model.to(device).train()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        running = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            running += loss.item()
        scheduler.step()
        acc = evaluate_fn(model) if evaluate_fn else float("nan")
        print(f"[{log_prefix}] epoch {epoch + 1}/{epochs} "
              f"loss={running / len(train_loader):.3f} test_acc={acc:.2f}%")
    return model


def train_distillation(student, teacher, train_loader, test_loader, epochs=15, lr=0.05,
                       temperature=4.0, alpha=0.7, device="cpu", evaluate_fn=None,
                       log_prefix="distill"):
    """Train a student with knowledge distillation.

    Loss = alpha * KL(soft_student || soft_teacher) * T^2 + (1-alpha) * CE(student, labels)
    """
    student.to(device).train()
    teacher.to(device).eval()
    optimizer = torch.optim.SGD(student.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    ce = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        student.train()
        running = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            with torch.no_grad():
                teacher_logits = teacher(images)
            student_logits = student(images)

            soft_targets = F.log_softmax(student_logits / temperature, dim=1)
            soft_teacher = F.softmax(teacher_logits / temperature, dim=1)
            kd_loss = F.kl_div(soft_targets, soft_teacher, reduction="batchmean") * (temperature ** 2)
            hard_loss = ce(student_logits, labels)
            loss = alpha * kd_loss + (1 - alpha) * hard_loss

            loss.backward()
            optimizer.step()
            running += loss.item()
        scheduler.step()
        acc = evaluate_fn(student) if evaluate_fn else float("nan")
        print(f"[{log_prefix}] epoch {epoch + 1}/{epochs} "
              f"loss={running / len(train_loader):.3f} test_acc={acc:.2f}%")
    return student
