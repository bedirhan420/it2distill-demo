# Rule base: gaussian-nie_tan-r6-o0-cov0.3 (teacher 0, student 0)

The model's decision is a weighted blend of ALL rules; each state is mostly decided by its few most active rules (see support / dominance).

3. **IF** *(always applicable)* **THEN** push right (p=1.00)  
   _support 0.43, dominant in 64% of states_
1. **IF** pole angular velocity is strongly negative to negative **THEN** push left (p=1.00)  
   _support 0.21, dominant in 23% of states_
6. **IF** cart velocity is strongly negative to negative **THEN** push left (p=1.00)  
   _support 0.17, dominant in 0% of states_
4. **IF** pole angle is strongly negative to near zero **AND** pole angular velocity is negative to near zero **THEN** push left (p=1.00)  
   _support 0.08, dominant in 11% of states_
5. **IF** cart velocity is near zero to strongly positive **AND** pole angular velocity is near zero to positive **THEN** push right (p=1.00)  
   _support 0.07, dominant in 0% of states_
2. **IF** cart position is strongly negative **AND** cart velocity is strongly negative to negative **AND** pole angle is negative to positive **THEN** push right (p=1.00)  
   _support 0.03, dominant in 1% of states_
