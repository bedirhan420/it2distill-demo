# Rule base: gaussian-nie_tan-r6-o0 (teacher 0, student 0)

The model's decision is a weighted blend of ALL rules; each state is mostly decided by its few most active rules (see support / dominance).

3. **IF** cart velocity is positive to strongly positive **AND** pole angle is strongly positive **AND** pole angular velocity is strongly positive **THEN** push right (p=1.00)  
   _support 0.49, dominant in 55% of states_
1. **IF** cart velocity is near zero to strongly positive **AND** pole angle is strongly negative to negative **AND** pole angular velocity is strongly negative **THEN** push left (p=1.00)  
   _support 0.26, dominant in 26% of states_
4. **IF** cart position is strongly negative to negative **AND** cart velocity is strongly negative **AND** pole angle is strongly negative **AND** pole angular velocity is strongly negative to negative **THEN** push left (p=1.00)  
   _support 0.11, dominant in 14% of states_
6. **IF** cart velocity is strongly negative **AND** pole angle is strongly negative **AND** pole angular velocity is strongly negative to negative **THEN** push left (p=1.00)  
   _support 0.07, dominant in 4% of states_
2. **IF** cart position is strongly negative to near zero **AND** cart velocity is strongly negative **AND** pole angle is strongly negative **AND** pole angular velocity is strongly negative to negative **THEN** push left (p=1.00)  
   _support 0.05, dominant in 1% of states_
5. **IF** cart velocity is strongly positive **AND** pole angle is strongly positive **AND** pole angular velocity is positive to strongly positive **THEN** push right (p=1.00)  
   _support 0.02, dominant in 1% of states_
