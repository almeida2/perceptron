package com.fatec.perceptron.service;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import java.util.Random;

class ST02CoberturaDeNeoroniosTests {

    private Perceptron perceptron;

    // Dataset da porta lógica AND
    private final double[][] X_AND = {
            { 0, 0 },
            { 0, 1 },
            { 1, 0 },
            { 1, 1 }
    };
    private final int[] y_AND = { 0, 0, 0, 1 };

    @BeforeEach
    void setUp() {
        // Inicializa com 2 entradas, taxa 0.1 e até 100 épocas
        perceptron = new Perceptron(2, 0.1, 100, new Random(42));
    }

    @Test
    @DisplayName("Porta AND - Deve retornar 0 (inativo) quando pelo menos uma entrada for 0")
    void deveRetornarZeroParaEntradasDaClasseNegativaAnd() {
        perceptron.treinar(X_AND, y_AND);

        assertEquals(0, perceptron.prever(new double[] { 0.0, 0.0 }));
        assertEquals(0, perceptron.prever(new double[] { 0.0, 1.0 }));
        assertEquals(0, perceptron.prever(new double[] { 1.0, 0.0 }));
    }
}